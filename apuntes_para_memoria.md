[21/30] D21 (multiparte): buscó 2x ['plazo días hábiles revisión de notas provisionales con el profesor', 'reclamación contra calificación definitiva plazo órgano competente']
  [Groq 429 - límite de tasa] Esperando 6s...
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "C:\Users\Miguel\Documents\GitHub\PECL_IA_LLM\fase3\ejecutar_fase3.py", line 740, in <module>
    main()
    ~~~~^^
  File "C:\Users\Miguel\Documents\GitHub\PECL_IA_LLM\fase3\ejecutar_fase3.py", line 555, in main
    turno = agente.responder_aislado(item["pregunta"])
  File "C:\Users\Miguel\Documents\GitHub\PECL_IA_LLM\fase3\agente.py", line 314, in responder_aislado
    return self.conversar(pregunta)
           ~~~~~~~~~~~~~~^^^^^^^^^^
  File "C:\Users\Miguel\Documents\GitHub\PECL_IA_LLM\fase3\agente.py", line 223, in conversar
    completion = self._llamar_llm(self.historial, permitir_tools=usar_tools)
  File "C:\Users\Miguel\Documents\GitHub\PECL_IA_LLM\fase3\agente.py", line 192, in _llamar_llm
    return self.client.chat.completions.create(**kwargs)
           ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^
  File "C:\Users\Miguel\AppData\Local\Programs\Python\Python313\Lib\site-packages\openai\_utils\_utils.py", line 298, in wrapper
    return func(*args, **kwargs)
  File "C:\Users\Miguel\AppData\Local\Programs\Python\Python313\Lib\site-packages\openai\resources\chat\completions\completions.py", line 1611, in create
    return self._post(
           ~~~~~~~~~~^
        "/chat/completions",
        ^^^^^^^^^^^^^^^^^^^^
    ...<53 lines>...
        stream_cls=Stream[ChatCompletionChunk],
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "C:\Users\Miguel\AppData\Local\Programs\Python\Python313\Lib\site-packages\openai\_base_client.py", line 1484, in post
    return cast(ResponseT, self.request(cast_to, opts, stream=stream, stream_cls=stream_cls))
                           ~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\Miguel\AppData\Local\Programs\Python\Python313\Lib\site-packages\openai\_base_client.py", line 1258, in request
    raise self._make_status_error_from_response(err.response) from None
openai.BadRequestError: Error code: 400 - tool call validation failed: attempted to call tool 'buscar_normalista_master_uah' which was not in request.tools
PS C:\Users\Miguel\Documents\GitHub\PECL_IA_LLM> 

Explicame pq ha fallado a las 12:12 ha mandado el groq un http 400

No fue culpa del límite de tasa (el 429 de justo antes solo hizo esperar 6 s). Lo que tumbó la ejecución fue un error del propio modelo al escribir el nombre de la herramienta, y mi código no supo recuperarse de él.

Qué pasó exactamente

  

  

El modelo escribió mal el nombre de la herramienta. Qwen no "selecciona" la herramienta de una lista: escribe el nombre token a token, como cualquier otro texto. En esa llamada escribió buscar_norma + lista en vez de buscar_norma + tiva, es decir, buscar_normalista_master_uah en lugar de buscar_normativa_master_uah. "Normalista" es una palabra española plausible y el muestreo con temperature=0.1 deja un pequeño margen para esos despistes. En 20 llamadas no pasó y en la 21.ª sí. Para probar si un nombre más corto reduce el error, se renombró la herramienta a `buscar_master_uah`.


  

  

  

Groq rechaza la petición entera. Groq comprueba en su servidor que cada llamada a herramienta use un nombre declarado en tools. Como buscar_normalista_master_uah no existía, no te devuelve la respuesta para que la corrijas tú: responde con un HTTP 400 (tool call validation failed) y descarta la generación.


  

  

  

Mi código no reconocía ese error. El _llamar_llm anterior solo reintentaba si el mensaje contenía "tool_use_failed". Este decía "tool call validation failed", así que lo trató como un error desconocido y lo relanzó.


  

  

  

Se perdieron las 20 preguntas ya hechas. El script guardaba todo al final, sin puntos de control intermedios, así que al caer en la 21 se perdió todo lo anterior.


  

  
Cambios que ya he hecho (justo antes de tu mensaje)

En agente.py:


  
Nombre más corto: la herramienta pasa a llamarse buscar_normativa_uah, con menos tokens donde equivocarse, y la temperatura del agente baja a 0.0.

  
Rescate de la llamada: si Groq devuelve ese 400, recojo la consulta del campo failed_generation, que sí venía bien escrita, y ejecuto la búsqueda con el nombre correcto. Si no se puede rescatar, reintento con otras temperaturas y, como último recurso, contesto sin herramientas en vez de abortar.

  
Esperas ante el 429: si Groq manda la cabecera Retry-After, espero lo que indica.

  

En ejecutar_fase3.py:


  
Puntos de control: cada pregunta se guarda en checkpoint_turnos_agente.json y cada veredicto del juez en checkpoint_calidad.json. Si se vuelve a cortar, al relanzarlo continúa donde se quedó. Con --reiniciar empieza de cero.

  

  

NOTE


  

  Todo esto está sin probar todavía: la prueba que lanzé con un error 400 simulado se canceló antes de terminar. Además, la ejecución anterior no dejó punto de control, así que esta vez se rehacen las 30 preguntas.


  

Vuelve a lanzarlo con:

powershell
python -m fase3.ejecutar_fase3

Para la memoria: este fallo merece un párrafo en la evaluación del agente. Muestra que el function calling no es infalible, porque el modelo puede inventarse nombres de herramientas, y que un agente robusto tiene que validar y recuperarse de esas salidas mal formadas.